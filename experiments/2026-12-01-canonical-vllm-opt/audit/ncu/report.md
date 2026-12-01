# Nsight Compute (`ncu`) Hardware-Counter & Kernel-Wastage Audit — `canonical-vllm-de7cf7f8-r55` on GB10 (`dgx2`)

**Host:** `dgx2` exclusively (`NVIDIA GB10` / `GB20B`, CC 12.1, 48 SMs, 24 MiB L2, 126.8 GiB unified LPDDR5X @ 273 GB/s peak)
**Image:** `spark-ds41f:canonical-vllm-de7cf7f8-r55` (`sha256`/ID `986a0699d03d`)
**Toolchain:** PyTorch `2.16.0.dev20261116+cu135`, CUDA `13.5`, TileLang `0.1.16+snapshot.571c406f`, Nsight Compute `2025.3.1.0`
**Sources Verified:** All 42 TileLang Python modules under `packages/spark_ds41/spark_ds41/tilelang/` verified SHA-256 byte-identical to `/opt/spark-ds41f/candidate/spark_ds41/spark_ds41/tilelang/` inside the image.
**Raw Receipts:** [`receipts/`](./receipts/) (`12` JSON files: Cold-L2 timings, interleaved A/B confirmations, and 37-metric `ncu` captures across all DS4.1 TP3 decode/prefill kernels).

---

## 1. Executive Summary & Ranked Optimization Opportunities

This hardware-counter audit profiled every major DS4.1 TP3 TileLang kernel on GB10 (`M = 1, 3, 6, 16, 24, 48`, plus `M = 36, 96` for `WO-A` and `4K / 64K / 256K` contexts for `indexer_score_v41`) using 37 calibrated `gb20b` `ncu` hardware counters and rotating-buffer Cold-L2 / interleaved A/B microbenchmarks (eliminating DVFS clock drift).

**Three headline findings stand out immediately on CUDA 13.5 + TileLang 0.1.16:**
1. **Unclaimed, 100% bit-exact decode fusions & tile fixes already sitting in the codebase** (`moe.py` decode `fuse_swiglu=True`, `wo.py` TP3 `split=False` in-kernel shard accumulation, `vocab.py` `grid_x=40 -> 192`, `gemm.py` `shared_down` `bN64_bK128_s3`) deliver **~1.2 to 2.0 ms/step (40L) combined** with minimal code risk and zero weight-layout changes.
2. **A severe CUDA 13.5 register-spill + bank-conflict regression in `indexer_score_v41` (`R=3` and `R=4`)**: contrary to the older CUDA 13.0 note in `TODO.md` ("`158` regs, `0` spills"), on CUDA 13.5 `R=3` hits its `160`-register ceiling and spills **1,163,616 local-memory (`lmem`) sectors (37.2 MB per source layer = 298 MB/step across 8 source layers at 256K `M=48`)** — nearly **2×** its actual `18.39 MB` KPool DRAM read! Simultaneously, a broken SMEM XOR swizzle in `contrib_bf16` causes **13.0 million 4-way shared-memory bank conflicts per layer**.
3. **L2 cache eviction & prefetch pathology on GB10**:
   - `l2_prefetch_kernel` tags `14.3 MB` as `L2::evict_last`, **but `spark_ds41/model/l2_prefetch.py` leaves `CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0`**, causing GB10 hardware to silently discard `evict_last` protection under intervening streaming traffic (`wo_b` after 20 MB interference: `113.4 µs` at `persist=0` vs `57.1 µs` at `persist=12 MB` — **2.0× faster**).
   - Meanwhile, `200 ns` pacing drives `229 GB/s` (84% of LPDDR5X peak), causing **+58.8 µs contention** whenever a prefetch spills into a concurrent DRAM-reading kernel; pacing at `400–600 ns` cuts contention by `18–21 µs` while preserving 100% L2 hit (`16.2 µs`).
   - `vocab_screen_greedy_partials` (`221.7 MB`) and `vocab_packed_projection` (`331.7 MB`) stream single-use weights with `evict_normal` (not `evict_first`), wiping all 24 MiB of L2 at the end of every step and generating **1.73M SMEM load bank conflicts**.

### Ranked Opportunity Table (TP3 Straggler Rank, 40 Target Layers + DSpark)

| Rank | Opportunity & Root Cause (`ncu` Evidence) | File & Pointer | Est. Step Savings (40L + Drafter) | Bit-Exact? | Confidence |
|---:|---|---|---:|---|---|
| **1** | **Enable `fuse_swiglu=True` for MoE decode (`block_M=16`)**: `w13` is already 64-col slab-interleaved for prefill; decode unfused writes `H` BF16 + launches 40 `moe_swiglu_cast` kernels (`8.8–17.7 µs/L`) and doubles FC1 L2 writes (`1.05 -> 0.47 MB` at `M=48`). Fused adds 0 regs (`106 -> 105`), 0 SMEM (`58 KB`). | [`moe.py`](file:///Users/christopherowen/projects/spark-ds41f/worktrees/dfly2/packages/spark_ds41/spark_ds41/tilelang/moe.py#L2187) | **`-904` to `-1,196 µs/step`** (`-22.6..-29.9 µs/L` across `M=1..48`, interleaved A/B) | **Yes** (`torch.equal` verified `M=1..48`) | **High** (measured A/B) |
| **2** | **Fix `indexer_score_v41` (`R=3`/`R=4`) CUDA 13.5 LMEM spill (`37.2 MB` / `53.7 MB`) + 13M SMEM bank conflicts**: `B_reg`/`exts[r]` spills `1.16M` LMEM sectors at `256K M=48`; `swz_col = h_col ^ ((p_row & 15) << 1)` on 16-bank stride creates 4-way bank conflicts (`6.35M` ld + `6.67M` st). Also consider lowering `_BLOCKMAX_MIN_ROWS` from `97` to `32–48` for `>=256K` (`topk_overhead = 106.5 µs/L` × 8L = `852 µs/step`). | [`indexer.py`](file:///Users/christopherowen/projects/spark-ds41f/worktrees/dfly2/packages/spark_ds41/spark_ds41/tilelang/indexer.py#L433-L660) | **`-400` to `-1,600 µs/step`** at `64K–256K` (`8` dense source layers; up to `-2.0 ms/step` w/ BlockMax at `256K M=48`) | **Yes** (swizzle + reg/SMEM layout only) | **High** (direct `ncu` spill + conflict proof) |
| **3** | **TP3 `WO-A` (`groups=3`) in-kernel shard accumulation (`split=False, block_K=128`) for `M <= 64`**: TP3 already has `3 × 16 = 48` N-tiles saturating all 48 SMs; `split=True` writes `0.30–2.37 MB` FP32 partials and runs 40 extra `splitk_reduce_cast` launches (`7.4–15.9 µs/L`). Also fix `4,608` SMEM bank conflicts in `fp8w_bf16_gemm_cast` epilogue. | [`wo.py`](file:///Users/christopherowen/projects/spark-ds41f/worktrees/dfly2/packages/spark_ds41/spark_ds41/tilelang/wo.py#L88-L115) | **`-168` to `-364 µs/step`** (`-4.2..-9.1 µs/L` across `M=1..48`, interleaved A/B) | **Yes** (same 4-shard FP32 order) | **High** (measured A/B) |
| **4** | **L2 Prefetch persistence + window-aware pacing**: Expose `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` (`8–12 MB` decode-only or persistent window) so `evict_last` actually protects prefetched lines (`-56.3 µs` survival test); use slower `400–600 ns` pacing for `WO`/`COMP` windows (`-18..-21 µs` less contention when racing `sparse_mla`/`wo_a`) while keeping `200 ns` for RoCE-hidden `FFN`/`NEXT`; remove dead `VLLM_L2_PREFETCH_GRID=2`. | [`l2_prefetch_kernel.py`](file:///Users/christopherowen/projects/spark-ds41f/worktrees/dfly2/packages/spark_ds41/spark_ds41/tilelang/l2_prefetch_kernel.py#L22-L84), [`l2_prefetch.py`](file:///Users/christopherowen/projects/spark-ds41f/worktrees/dfly2/packages/spark_ds41/spark_ds41/model/l2_prefetch.py#L83-L119) | **`-250` to `-700 µs/step`** (depends on window overlap & L2 survival across 40L) | **Yes** (cache hints only) | **Medium–High** (needs live 40L sweep) |
| **5** | **Fuse `glp_steer` into `mhc_project_streams` (or gate launch when unsteered)**: `glp_steer` runs 27×/step (`7.9–42.7 µs/L` = `213–1,153 µs/step` active; `103 µs/step` dead launch even when `rows=0`), re-reads `parts` + `residual` (`LD_s/r = 8.33`, half coalesced) right before `mhc_project_streams` reads them again! | [`glp.py`](file:///Users/christopherowen/projects/spark-ds41f/worktrees/dfly2/packages/spark_ds41/spark_ds41/tilelang/glp.py#L44-L165) | **`-103 µs/step`** (unsteered gate) / **`-200` to `-800 µs/step`** (steered, fused into mHC) | **Yes** (identical FP32 fold order) | **High** (direct `ncu` proof) |
| **6** | **Forward-fuse `mhc_finalize_norm` + eliminate `mhc_project_streams` 30K–92K SMEM bank conflicts**: `mhc_project_streams` runs **80×/step** (`1.41–2.22 ms/step`), `Grid=(40,1)` leaves 8 SMs idle, `Regs=246`, `SMEM=57 KB`, **`ShBkSt = 30,720–92,160`** per call (`2.46M–7.37M` conflicts/step!). `mhc_finalize_norm` runs 80×/step (`752 µs/step`), writing unused BF16 `y` alongside MXFP8 `yq`/`ysf`. | [`mhc.py`](file:///Users/christopherowen/projects/spark-ds41f/worktrees/dfly2/packages/spark_ds41/spark_ds41/tilelang/mhc.py#L159-L272) | **`-200` to `-500 µs/step`** (bank-conflict fix + skip unused BF16 `y` write or fuse norm) | **Yes** (layout/epilogue) | **Medium–High** |
| **7** | **Raise `vocab` `refine_vocab_greedy_partials` `grid_x` from `40` to `192` + add `evict_first` & fix `1.73M` SMEM bank conflicts in `vocab_screen_greedy_partials` / `packed_vocab_projection`**: `grid_x=40` leaves 8 SMs idle at `2.1%` occupancy (`254` regs, `72%` long scoreboard); `grid_x=192` saves `-8.2..-42.0 µs/call` (`× 1..6` calls/step) with `0.0 µs` penalty at low `active_cnt`. Streaming `221.7 MB` `W_q` with `evict_normal` flushes all 24 MiB L2. | [`vocab.py`](file:///Users/christopherowen/projects/spark-ds41f/worktrees/dfly2/packages/spark_ds41/spark_ds41/tilelang/vocab.py#L4333) | **`-50` to `-250 µs/step`** (`grid_x=192`) + **`-80` to `-200 µs/step`** (SMEM swizzle + `evict_first`) | **Yes** (persistent wave loop) | **High** (`grid_x` measured A/B) |
| **8** | **Retune `shared_down` TP3 `(5120, 768)` from `bN128_bK64_s2_t64` to `bN64_bK128_s3_t128` (or `bN32_bK128_s3_t128`)**: Shipped config hits **`255` registers/thread (`4.2%` occupancy!)** and `40` CTAs (8 SMs idle). Retune wins across every `M=1..48`. | [`gemm.py`](file:///Users/christopherowen/projects/spark-ds41f/worktrees/dfly2/packages/spark_ds41/spark_ds41/tilelang/gemm.py#L2785-L2790) | **`-44` to `-112 µs/step`** (`-1.1..-2.8 µs/L` across `M=1..48`, interleaved A/B) | **Yes** (same K order) | **High** (measured A/B) |
| **9** | **Fix `sparse_mla` `merge` uncoalesced loads (`LD_s/r = 5.03`) + `swa`/`extend` `86K` SMEM bank conflicts**: `sparse_mla_merge` reads `0.25–3.96 MB` of FP32 `Partial` with `5.03` sectors/request (31% coalescing efficiency!), taking `7.1–22.6 µs/L` (`270–859 µs / 38L`). `swa`/`extend` incur `86K` ld + `86K` st SMEM bank conflicts. | [`sparse_mla.py`](file:///Users/christopherowen/projects/spark-ds41f/worktrees/dfly2/packages/spark_ds41/spark_ds41/tilelang/sparse_mla.py#L712-L915) | **`-120` to `-300 µs/step`** (`M=6..24` across 38 indexed layers) | **Yes** | **Medium** |
| **10** | **Add `evict_first` to single-use dense MXFP8 GEMMs (`wq_b`, `wo_b`, `dspark.main_proj`, `router_gate`)**: Currently ALL dense GEMMs use `evict_normal` (0% `evict_first`). In MoE FC1 (`M=1..6`), `evict_first` alone saved **`17.4–29.7 µs/L` (`0.70–1.19 ms/40L`)** over `evict_normal` by preventing L2 writeback/thrashing of dirty activations & prefetched weights. | [`gemm.py`](file:///Users/christopherowen/projects/spark-ds41f/worktrees/dfly2/packages/spark_ds41/spark_ds41/tilelang/gemm.py#L239-L264) | **`-100` to `-300 µs/step`** (preserves L2 residency for KV/activations/prefetches) | **Yes** (cache hint only) | **Medium** (MoE-proven; dense needs end-to-end test) |

---

## 2. GB10 (`gb20b`) Hardware Counter Calibration & Methodology

1. **Unified LPDDR5X Counter Mapping on `GB20B` (SM 12.1):**
   - On GB10's unified-memory SoC, discrete `dram__*` and `fbpa__*` counters do **not** exist (`0` metrics returned by `ncu --query-metrics --chip gb20b`; `dram__bytes_read.sum` returns `n/a`).
   - Calibration against a known 16.777 MiB (`524,288` 32-byte sectors) vector add kernel (`y = x + 1.0`) confirmed exact 100.05% byte accounting through the L2 (`lts`) sysmem aperture:
     - **Off-L2 LPDDR5X Reads:** `lts__d_sectors_fill_sysmem.sum × 32` (`524,539 × 32 = 16.785 MB`, `lts__d_sectors_fill_device.sum = 0`).
     - **L2 Writes (dirty writeback traffic):** `lts__t_sectors_op_write.sum × 32` (`524,769 × 32 = 16.793 MB`).
     - **TMA Bulk Loads (bypassing LSU pipe):** `l1tex__m_xbar2l1tex_read_sectors_mem_global_op_tma_ld.sum × 32`.
     - **L2 Cache Eviction Policy Verification:** `lts__t_sectors_evict_{first,last,normal}.sum × 32`.
     - **LSU Coalescing Efficiency:** `LD_s/r = l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` (16.0 = 100% coalesced 16-byte `uint4`/vectorized loads; 4.0 = 100% coalesced 4-byte loads).
     - **LMEM Spills:** `(l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum + ..._op_st.sum) × 32`.
2. **Cold-L2 Rotation & Interleaved A/B Anti-DVFS Discipline:**
   - Every single-kernel `ncu` profile used `--profile-from-start off --cache-control all` so warmup/JIT kernels were excluded and L2 was flushed before every profiled kernel.
   - Timing benchmarks rotated across weight copies totaling $\ge 96\text{ MiB}$ ($> 4\times$ GB10's 24 MiB L2).
   - **Critical methodological catch:** non-interleaved sequential benchmarks on GB10 exhibited up to $\pm 12\%$ DVFS boost drift (which initially made `wo_b` `bN64_bK256` look faster than `bN128_bK128`). Re-testing every candidate with **60-iteration alternating interleaved A/B** (`confirm_bench.json`, `deepdive_bench.json`) cleanly separated real hardware wins from DVFS noise and proved `wo_b` `bN128_bK128` is already optimal at `271.6 GB/s` (99.5% of peak).

---

## 3. Kernel Family Deep Dives & Quantitative `ncu` Tables

### 3.1 MoE Pipeline (`moe.py`, TP3: `E=384, topk=6, H=5120, I=768`)

Source receipts: [`moe_bench.json`](./receipts/moe_bench.json), [`moe_ncu.json`](./receipts/moe_ncu.json), [`confirm_bench.json`](./receipts/confirm_bench.json).

#### Hardware Counters (`ncu`, Cold-L2)

| Kernel & `M` | Grid | `ncu` (µs) | Regs | SMEM | Occ% | L2 Hit% | L1 Hit% | SysRd (MB) | L2Wr (MB) | TMA Rd (MB) | Theo Rd (MB) | LD s/r | ShBkLd | LMEM | Top Warp Stall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `moe_dispatch_M1` | `(1,1)` | 9.9 | 39 | 26 KB | 30.8 | 61.5 | 54.5 | 0.01 | 0.02 | 0.00 | 0.01 | 1.00 | 2 | 0 | `barrier` (37.8%) |
| `moe_fc1_M1` (`E=6`) | `(12,6)` | 112.1 | 106 | 58 KB | **8.3** | 2.0 | 12.1 | 24.20 | 0.03 | 23.59 | 24.06 | 3.41 | 0 | 0 | `wait` (10.4%) |
| `moe_swiglu_M1` | `(8,6)` | 8.8 | 34 | 1 KB | **6.2** | 49.6 | 22.0 | 0.04 | 0.02 | 0.00 | 0.02 | 2.50 | 0 | 0 | `long_sb` (68.6%) |
| `moe_fc1_fused_M1` | `(12,6)` | 116.7 | 105 | 58 KB | 8.3 | 2.2 | 10.0 | 24.21 | **0.02** | 23.59 | 24.06 | 3.38 | 0 | 0 | `wait` (10.4%) |
| `moe_fc2_M1` | `(40,6)` | 64.8 | 96 | 58 KB | **8.3** | 2.9 | 27.1 | 12.13 | 0.10 | 11.80 | 12.04 | 2.58 | 0 | 0 | `long_sb` (10.3%) |
| `moe_combine_M1` | `(5,1)` | 10.2 | 36 | 1 KB | **8.3** | 17.3 | 4.3 | 0.08 | 0.02 | 0.00 | 0.07 | 9.08 | 0 | 0 | `long_sb` (91.7%) |
| `moe_dispatch_M6` | `(1,1)` | 9.4 | 39 | 26 KB | 30.7 | 66.9 | 83.0 | 0.01 | 0.04 | 0.00 | 0.01 | 2.50 | 6 | 0 | `barrier` (32.0%) |
| `moe_fc1_M6` (`E=35`) | `(12,36)` | 638.3 | 106 | 58 KB | **8.3** | 1.7 | 13.2 | 140.66 | 0.26 | 137.63 | 140.35 | 3.27 | 0 | 0 | `wait` (8.2%) |
| `moe_swiglu_M6` | `(8,36)` | 11.5 | 34 | 1 KB | 33.3 | 29.0 | 22.9 | 0.13 | 0.04 | 0.00 | 0.11 | 2.52 | 0 | 0 | `long_sb` (60.6%) |
| `moe_fc1_fused_M6` | `(12,36)` | 641.1 | 105 | 58 KB | 8.3 | 1.7 | 10.9 | 140.67 | **0.12** | 137.63 | 140.35 | 3.23 | 0 | 0 | `wait` (8.3%) |
| `moe_fc2_M6` | `(40,36)` | 376.3 | 96 | 58 KB | **8.3** | 2.5 | 28.7 | 70.50 | 0.58 | 68.81 | 70.20 | 2.48 | 0 | 0 | `long_sb` (8.5%) |
| `moe_combine_M6` | `(5,6)` | 11.2 | 36 | 1 KB | **8.2** | 5.2 | 4.2 | 0.44 | 0.07 | 0.00 | 0.43 | 9.08 | 0 | 0 | `long_sb` (71.3%) |
| `moe_dispatch_M48` | `(1,1)` | 13.4 | 39 | 26 KB | 31.9 | 84.1 | 74.2 | 0.01 | 0.22 | 0.00 | 0.01 | 4.00 | 36 | 0 | `lg_throt` (32.9%) |
| `moe_fc1_M48` (`E=200`) | `(12,288)` | 3167.5 | 106 | 58 KB | **8.3** | 2.2 | 15.4 | 803.28 | 1.05 | 786.43 | 802.20 | 3.81 | 0 | 0 | `wait` (8.9%) |
| `moe_swiglu_M48` | `(8,288)` | 17.7 | 34 | 1 KB | 75.3 | 12.2 | 22.0 | 0.92 | 0.26 | 0.00 | 0.88 | 2.73 | 0 | 0 | `long_sb` (92.1%) |
| `moe_fc1_fused_M48` | `(12,288)` | 3182.2 | 105 | 58 KB | 8.3 | 2.2 | 12.9 | 803.19 | **0.47** | 786.43 | 802.20 | 3.75 | 0 | 0 | `wait` (9.0%) |
| `moe_fc2_M48` | `(40,288)` | 1749.2 | 96 | 58 KB | **8.3** | 2.5 | 31.9 | 402.62 | 3.40 | 393.22 | 401.10 | 2.73 | 0 | 0 | `wait` (9.0%) |
| `moe_combine_M48` | `(5,48)` | 22.2 | 36 | 1 KB | 37.4 | 1.1 | 4.2 | 3.47 | 0.50 | 0.00 | 3.44 | 9.08 | 0 | 0 | `long_sb` (109.5%) |

#### Key MoE Findings & Interleaved A/B Confirmations
- **Weight Bandwidth Efficiency is Near-Ideal:** Both `moe_fc1` (`TMAMB = 786.43 MB` = 100.00% of theoretical `200 × 1536 × 2560` MXFP4 bytes; `SysRd = 803.28 MB` = `253.6 GB/s` = **92.9% of peak** at `M=48`) and `moe_fc2` (`TMAMB = 393.22 MB` = 100.00% exact; `230.2 GB/s` at `M=48`) have **zero** TMA weight wastage, **0** SMEM bank conflicts, and **0** LMEM spills.
- **Confirmed Win — Decode Fused SwiGLU (`fuse_swiglu=True` at `block_M=16`):**
  - `moe.py:2187` restricts `fuse_swiglu=True` to `prefix == "prefill_"` (`block_M=64`), even though `prepare_weight()` already slab-interleaves `w13` for all heights!
  - Interleaved A/B Cold-L2 full-pipeline timing (`dispatch -> fc1 -> [swiglu] -> fc2 -> combine`):
    - **`M= 1`**: `185.9 -> 163.3 µs` (**`-22.6 µs/L` = `-904 µs/40L`**, `-12.14%`, `torch.equal = True`)
    - **`M= 6`**: `859.0 -> 829.2 µs` (**`-29.9 µs/L` = `-1,196 µs/40L`**, `-3.48%`, `torch.equal = True`)
    - **`M=16`**: `1944.4 -> 1920.0 µs` (**`-24.4 µs/L` = `-976 µs/40L`**, `-1.25%`, `torch.equal = True`)
    - **`M=48`**: `4769.4 -> 4739.9 µs` (**`-29.6 µs/L` = `-1,184 µs/40L`**, `-0.62%`, `torch.equal = True`)
  - Cuts `FC1` L2 writes in half (`1.05 -> 0.47 MB`), removes 40 `moe_swiglu_cast` launches/step (`8.8–17.7 µs/L`), and lets `FC2`'s PDL weight-preload prologue overlap directly with `FC1`'s tail.
- **Confirmed Hardware Value of `evict_first`:** Disabling `eviction_policy="evict_first"` on `moe_fc1` regressed `M=1` from `130.8 -> 160.5 µs` (`+29.7 µs/L` = `+1.19 ms/40L`) and `M=6` from `592.6 -> 610.0 µs` (`+17.4 µs/L`).
- **`num_stages=3` vs `2` on `FC2` (`down_num_stages`):** `SMEM = 58 KB` locks `FC1`/`FC2` to 1 CTA/SM (`8.3%` occ). `down_num_stages=3` beats `2` across `M=1..24` (`-1.2..-13.8 µs/L`), while `s=2` wins only at `M=48` (`1633.0` vs `1651.4 µs`); keeping `down_num_stages=3` for decode is justified.

---

### 3.2 Dense MXFP8 GEMMs & `WO-A` (`gemm.py`, `wo.py`, `linear.py`)

Source receipts: [`dense_bench.json`](./receipts/dense_bench.json), [`dense_ncu.json`](./receipts/dense_ncu.json), [`confirm_bench.json`](./receipts/confirm_bench.json), [`deepdive_bench.json`](./receipts/deepdive_bench.json).

#### Hardware Counters (`ncu`, Cold-L2)

| Projection & `M` (TP3 Shape) | Shipped Tile | Grid | `ncu` (µs) | Regs | SMEM | Occ% | L2 Hit% | L1 Hit% | SysRd (MB) | Theo W+A (MB) | L2Wr (MB) | LD s/r | ShBkLd | Top Stall |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fused_wqa_wkv_M1` `(608,5120)` | `bN32 bK256 s4` | `(19,1)` | 25.5 | 60 | 50 KB | **8.3** | 33.6 | 0.7 | 3.13 | 3.22 | 0.01 | 14.33 | 0 | `long_sb` (52.1%) |
| `fused_wqa_wkv_M48` | `bN32 bK256 s4` | `(19,1)` | 25.0 | 93 | 83 KB | **8.3** | 57.9 | 6.4 | 3.38 | 3.46 | 0.11 | 15.33 | 0 | `long_sb` (40.5%) |
| `wq_b_M6` `(12288,1280)` TC | `bN128 bK128 s3` | `(96,1)` | 69.3 | 87 | 56 KB | **8.3** | 11.2 | 2.9 | 15.76 | 15.79 | 0.16 | 14.29 | 0 | `long_sb` (80.0%) |
| `wq_b_M48` TC | `bN64 bK128 s3` | `(192,1)` | 72.4 | 107 | 44 KB | 16.2 | 44.9 | 15.2 | 15.82 | 15.85 | 2.14 | 15.56 | 561 | `long_sb` (72.5%) |
| `shared_up_M6` `(1536,5120)` TC | `bN32 bK256 s3` | `(48,1)` | 38.4 | 72 | 38 KB | **8.3** | 33.5 | 1.8 | 7.92 | 7.93 | 0.03 | 14.52 | 0 | `long_sb` (89.3%) |
| `shared_up_M48` TC | `bN64 bK128 s2` | `(24,1)` | 46.5 | 92 | 29 KB | **8.3** | 42.6 | 10.3 | 8.14 | 8.15 | 0.29 | 15.56 | 0 | `long_sb` (54.8%) |
| `shared_down_M6` `(5120,768)` | `bN128 bK64 s2 t64` | `(40,1)` | 25.2 | **255** | 20 KB | **4.2** | 12.2 | 4.7 | 3.99 | 3.96 | 0.07 | 14.10 | 0 | `long_sb` (74.0%) |
| `shared_down_M48` | `bN128 bK64 s2` | `(40,1)` | 26.2 | 112 | 24 KB | **8.3** | 35.8 | 20.1 | 3.99 | 3.99 | 0.99 | 11.53 | 0 | `long_sb` (74.1%) |
| `wo_b_M6` `(5120,3072)` TC | `bN128 bK128 s3` | `(40,1)` | 68.9 | 87 | 56 KB | **8.3** | 11.3 | 2.1 | 15.78 | 15.77 | 0.07 | 14.29 | 0 | `long_sb` (74.0%) |
| `wo_b_M48` TC | `bN128 bK128 s2` | `(40,1)` | 71.2 | 140 | 46 KB | **8.3** | 29.7 | 9.3 | 15.91 | 15.91 | 1.00 | 15.12 | 0 | `long_sb` (63.1%) |
| `dspark_main_M6` `(1728,15360)` | `bN32 bK256 s3` | `(54,1)` | 120.5 | 72 | 38 KB | 9.4 | 33.4 | 1.7 | 26.68 | 26.67 | 0.03 | 14.52 | 0 | `long_sb` (48.6%) |
| `dspark_main_M48` | `bN64 bK256 s3` | `(27,1)` | 128.9 | 130 | 87 KB | **8.3** | 42.1 | 4.7 | 27.35 | 27.32 | 0.25 | 15.05 | 0 | `long_sb` (42.2%) |
| `wo_a_ship_M6` `3×(1024,4096)` | `sp=T bM16 bK256` | `(48,4)` | 62.0 | 168 | 81 KB | 8.3 | 15.1 | 1.7 | 12.78 | 12.75 | **0.31** | 15.64 | 0 | `long_sb` (59.2%) |
| `wo_a_red_M6` (`splitk_reduce`) | `sh=4` | `(24,2)` | 7.4 | 34 | 1 KB | 8.2 | 8.5 | 23.9 | **0.30** | — | 0.03 | 16.00 | 0 | `long_sb` (72.8%) |
| `wo_a_ship_M48` | `sp=T bM64 bK128` | `(48,4)` | 78.5 | 197 | 65 KB | 8.3 | 57.6 | 5.3 | 13.80 | 13.79 | **2.37** | 15.66 | 0 | `long_sb` (37.2%) |
| `wo_a_red_M48` (`splitk_reduce`) | `sh=4` | `(24,12)` | 15.7 | 34 | 1 KB | 41.6 | 2.5 | 0.4 | **2.37** | — | 0.20 | 16.00 | 0 | `long_sb` (96.7%) |
| `wo_a_bk64in_M48` *(alt test)* | `sp=F bM64 bK64` | `(48,1)` | 118.4 | 167 | 33 KB | **8.3** | 56.4 | 0.6 | 13.81 | 13.79 | 0.25 | 15.33 | **6912** | `long_sb` (26.6%) |
| `wo_a_ship_M96` | `sp=F bM96 bK128` | `(48,1)` | 81.2 | **255** | 81 KB | 8.3 | 70.3 | 0.2 | 15.00 | 14.98 | 0.45 | 15.78 | **4608** | `wait` (24.9%) |

#### Key Dense GEMM & `WO-A` Findings (Including `TODO.md` Decode #16 Resolution)
- **`TODO.md` Decode #16 (`WO-A` `block_K=64` vs `128` vs `256` & `split=False`) RESOLVED:**
  - `ncu` proves why `block_K=64` is **NOT** the right TP3 fix: even though `block_K=64` halves SMEM (`65 -> 33 KB`), `Grid = (48, 1)` on 48 SMs still runs **only 1 CTA/SM (`Occ = 8.3%`)** while doubling K-loop iterations/barriers and adding `6,912` SMEM bank conflicts (`118.4 µs` vs `69–80 µs`).
  - Instead, the true TP3 wastage is **`split=True` on `groups=3` (`buckets 16, 32, 64`)**: `wo.py:113` only disabled `split=True` for `buckets 96, 128`, leaving `M=1..64` writing **`0.30–2.37 MB` of FP32 partials** to L2/DRAM and launching 40 extra `splitk_reduce_cast` kernels (`7.4–15.9 µs/L`), even though `3 groups × 16 N-tiles = 48 CTAs` already fills 100% of GB10's 48 SMs!
  - **Interleaved A/B Cold-L2 confirmation (`confirm_bench.json` + `deepdive_bench.json`), `split=False, block_K=128` vs shipped `split=True`:**
    - `M= 1`: `55.3 -> 51.2 µs` (**`-4.2 µs/L` = `-168 µs/40L`**)
    - `M= 3`: `56.1 -> 50.1 µs` (**`-6.0 µs/L` = `-240 µs/40L`**)
    - `M= 6`: `55.4 -> 50.5 µs` (**`-4.9 µs/L` = `-196 µs/40L`**)
    - `M=16`: `55.3 -> 50.7 µs` (**`-4.6 µs/L` = `-184 µs/40L`**)
    - `M=24`: `58.0 -> 51.9 µs` (**`-6.2 µs/L` = `-248 µs/40L`**)
    - `M=36`: `59.5 -> 52.4 µs` (**`-7.0 µs/L` = `-280 µs/40L`**)
    - `M=48`: `62.4 -> 53.4 µs` (**`-9.1 µs/L` = `-364 µs/40L`**)
  - *(Note: `wo_a` `fp8w_bf16_gemm_cast` also has `4,608` SMEM bank conflicts in its `C_shared` epilogue at `M=96` and hits `255` regs — fixing that epilogue swizzle adds further headroom.)*
- **`shared_down` TP3 `(5120, 768)` Retune Confirmed:** Shipped `bN128_bK64_s2_t64` hits **`255` regs (`4.2%` occ!)** and `40` CTAs (8 SMs idle). Interleaved A/B confirmed `bN64_bK128_s3_t128` (`80` CTAs) wins across ALL `M`: **`-1.1` to `-1.6 µs/L` (`-44..-64 µs/40L`)** (`bN32_bK128_s3_t128`: **`-1.8 µs/L` at `M=1`, `-2.8 µs/L` at `M=48` = `-72..-112 µs/40L`**).
- **`wo_b` TP3 `(5120, 3072)` Confirmed ALREADY Optimal:** Interleaved A/B proved `bN128_bK128_s3` runs at `56.9–62.4 µs` (**`271.6 GB/s` = 99.5% of peak**), beating `bN64_bK256` (`+8.8..+11.6 µs`) and `bN32_bK256` (`+12.4..+17.4 µs`) because `tile_contiguous=True` aligns 128×128 slabs.
- **Zero-Padded TP3 Weights Audit:**
  - `attention.py:_trim_padded_groups()` **already trims** TP3 Rank 2 down from 3 groups/24 heads to 2 groups/16 heads (`wq_b`, `wo_a`, `wo_b`, `sparse_mla`) — no wasted attention work on Rank 2!
  - Remaining minor TP3 zero-padding: `fused_wqa_wkv` (`1792 -> 1824`, 32 cols = `1.79%` = `0.16 MB/L` on Rank 2), `dspark.main_proj` (`5120 -> 5184`, 64 cols = `1.25%` = `0.98 MB` on Rank 2), and `lm_head` (`129280 -> 129408`, 128 cols = `0.10%`). All are minor and off the critical path (Ranks 0/1 are the stragglers).
- **Dense GEMM TMA & Eviction Policy Gap:** `TMAMB = 0.00` across every dense MXFP8 GEMM (`TL_DISABLE_WARP_SPECIALIZED=True` uses LSU `cp.async`), and `Ev1st = 0.00 MB` (every dense weight streams with `evict_normal`).

---

### 3.3 Sparse MLA & Indexer (`sparse_mla.py`, `indexer.py`)

Source receipts: [`attn_mhc_glp_bench.json`](./receipts/attn_mhc_glp_bench.json), [`attn_mhc_glp_ncu.json`](./receipts/attn_mhc_glp_ncu.json), [`idx_rg_ncu.json`](./receipts/idx_rg_ncu.json).

#### Hardware Counters (`ncu`, Cold-L2)

| Kernel & Shape | Grid | `ncu` (µs) | Regs | SMEM | Occ% | L2 Hit% | L1 Hit% | SysRd (MB) | L2Wr (MB) | LD s/r | ShBkLd | ShBkSt | **LMEM Sec** | Top Stall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `smla_swa_M1` (`H=24`, ext) | `(1,1)` | 22.1 | 177 | 88 KB | 16.6 | 46.6 | 0.4 | 0.13 | 0.04 | 15.95 | **1,793** | **1,793** | 0 | `short_sb` (23.8%) |
| `smla_split_M1` (`512 idx`) | `(5,2)` | 18.2 | 184 | 70 KB | 8.3 | 67.0 | 22.4 | 0.30 | 0.26 | 14.96 | 0 | 6 | 0 | `long_sb` (50.8%) |
| `smla_merge_M1` | `(24,1)` | 7.1 | 48 | 2 KB | 8.3 | 12.2 | 10.9 | 0.25 | 0.03 | **5.03** | 0 | 0 | 0 | `long_sb` (66.3%) |
| `smla_decode_M6` (`512 idx`) | `(5,1,6)` | 27.5 | 168 | 88 KB | 16.5 | 54.0 | 30.3 | 1.39 | **1.49** | 14.30 | 0 | 151 | 0 | `long_sb` (30.7%) |
| `smla_merge_M6` | `(24,6)` | 14.2 | 48 | 2 KB | 23.9 | 5.3 | 11.4 | **1.49** | 0.16 | **5.03** | 0 | 0 | 0 | `long_sb` (85.3%) |
| `smla_decode_M16` (`512 idx`) | `(5,1,16)` | 40.5 | 168 | 88 KB | 16.5 | 56.5 | 30.1 | 3.37 | **3.96** | 14.30 | 0 | 227 | 0 | `long_sb` (32.4%) |
| `smla_merge_M16` | `(24,16)` | 22.6 | 48 | 2 KB | 54.7 | 4.2 | 11.5 | **3.96** | 0.40 | **5.03** | 0 | 0 | 0 | `long_sb` (104.7%) |
| `smla_swa_M48` (`H=24`, ext) | `(1,48)` | 32.1 | 177 | 88 KB | 16.6 | 44.6 | 0.4 | 2.95 | 1.19 | 15.60 | **86,064** | **86,243** | 0 | `long_sb` (51.1%) |
| `smla_extend_M48` (`512 idx`) | `(1,48)` | 96.0 | 237 | 90 KB | 16.6 | 37.9 | 1.1 | 7.93 | 1.21 | 14.70 | **86,016** | **86,499** | 0 | `wait` (22.8%) |
| `indexer_4K_M6` (`R=3`) | `(64,2)` | 17.4 | 158 | 15 KB | 21.9 | 55.5 | 50.4 | 0.32 | 0.26 | 4.00 | **12,288** | **12,288** | **3,372** | `long_sb` (57.8%) |
| `indexer_64K_M6` (`R=3`) | `(144,2)` | 43.8 | 160 | 15 KB | 24.3 | 55.0 | 23.1 | 4.51 | 1.24 | 5.12 | **197,135** | **199,017** | **44,164** | `long_sb` (44.6%) |
| `indexer_64K_M48` (`R=3`) | `(144,16)` | 265.0 | 160 | 15 KB | 24.4 | 93.9 | 23.9 | 4.82 | 9.91 | 5.12 | **1,587,705** | **1,661,904** | **367,208** | `long_sb` (37.1%) |
| `indexer_256K_M6` (`R=3`) | `(144,2)` | 160.8 | 160 | 15 KB | 24.7 | 51.9 | 18.0 | 17.91 | 3.63 | 5.62 | **789,005** | **802,318** | **143,240** | `long_sb` (55.1%) |
| `indexer_256K_M48` (`R=3`) | `(144,16)` | 728.4 | 160 | 15 KB | 24.6 | 82.7 | 26.2 | 18.39 | 28.78 | 5.62 | **6,353,000** | **6,649,103** | **1,162,156** | `long_sb` (28.9%) |

#### `indexer_score_v41` Root-Cause Diagnosis (`idx_rg_ncu.json`, 256K `M=48`)

| Variant | Cold Bench (µs) | `ncu` (µs) | Regs | Occ% | LMEM Ld Sectors | LMEM St Sectors | LMEM Spill Traffic | ShBkLd | ShBkSt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `row_group=2` | 663.5 | 894.2 | 140 | 24.6 | **0** | **0** | **0.00 MB** | 6,333,872 | 6,893,515 |
| **`row_group=3` (shipped decode)** | **583.5** | **728.7** | **160** | 24.6 | **1,054,720** | **108,896** | **37.24 MB** | **6,349,245** | **6,672,540** |
| **`row_group=4` (shipped prefill)** | 686.2 | 894.0 | 176 | 16.6 | **1,571,364** | **107,532** | **53.72 MB** | 6,291,652 | 6,291,456 |

- **LMEM Spill Bug (`indexer.py:415,433,582`):** Under CUDA 13.5, `R=3` exceeds 160 registers (the 3-CTA/SM target) due to `B_reg[3][2][16]` + `A_reg[2][32]` + `pre_v[2]` + `acc[16]` + dynamic `exts[r]` indexing (`r = rp + (tx >> 6)` at line 582), spilling **`37.24 MB`** of local memory inside the 4,096-iteration `256K` loop (`1.41 MB` at `64K M=6`, `11.75 MB` at `64K M=48`, `37.24 MB` at `256K M=48`)! Raising the reg budget to `168` (`65536 / (3 × 128) = 170` still fits 3 CTAs/SM!) or moving `B_reg[2]` / `exts` to SMEM (`Q_shared` is already idle after prologue — only `15 KB` of `33 KB` per CTA is used!) eliminates the spill completely.
- **13.0M SMEM Bank Conflicts (`indexer.py:572-574, 594`):** `contrib_bf16` has row stride `32 × 2B = 64B` = **16 banks**. `swz_col = h_col ^ ((p_row & 15) << 1)` only permutes within banks `0..15`, so even `p_row` (`0, 2, 4, 6`) collide 4-way on banks `{0..3}` on every store and 2-way on every read (`p` vs `p+16`). Changing `contrib_bf16` stride to `36` bf16 (18 banks, +0.5 KB SMEM) or fixing the XOR bit-shift eliminates all **13.0M conflicts/layer**.
- **Top-K Score Roundtrip (`_BLOCKMAX_MIN_ROWS = 97`):** At `256K M=48`, `IndexerV41Plan` runs `score_only = 583.7 µs` + `topk_overhead = 106.5 µs` (`852 µs/step` across 8 source layers) because BlockMax-32 only activates at `rows >= 97` (`indexer.py:81`). Screening BlockMax-32 (or fused score+blockmax on `R=3`) down to `M >= 24..48` at `>= 256K` avoids re-reading `25.2 MB` of `Scores`.
- **`sparse_mla` Findings:**
  - `sparse_mla_merge` reads `0.25–3.96 MB` of FP32 `Partial` at `LD_s/r = 5.03` (31% coalescing efficiency!), taking `7.1–22.6 µs/L` (`270–859 µs` across 38 indexed layers).
  - `sparse_mla` `swa` and `extend` routes incur `86K` ld + `86K` st SMEM bank conflicts at `M=48` (while `decode`/`split` have `0` ld conflicts!).
  - At `M=24`, `decode` (`53.6 µs`) vs `extend` (`59.6 µs`) is close; `decode` still wins up to `M=24` and `extend` wins at `M=48`.

---

### 3.4 mHC, GLP Steering, and Router (`mhc.py`, `glp.py`, `router.py`)

Source receipts: [`attn_mhc_glp_bench.json`](./receipts/attn_mhc_glp_bench.json), [`attn_mhc_glp_ncu.json`](./receipts/attn_mhc_glp_ncu.json).

#### Hardware Counters (`ncu`, Cold-L2) & Cold-L2 Wall Times

| Kernel & `M` (Calls/Step) | Grid | Cold (µs) | `ncu` (µs) | Regs | SMEM | Occ% | L2 Hit% | SysRd (MB) | L2Wr (MB) | LD s/r | ShBkSt | LMEM | Top Stall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mhc_project_M1` (**80×**) | `(40,1)` | 17.6 | 19.5 | **246** | 57 KB | **8.3** | 6.9 | 2.08 | 0.07 | 8.39 | **30,720** | 0 | `long_sb` (50.2%) |
| `mhc_project_M6` (**80×**) | `(40,1)` | 17.5 | 26.3 | **246** | 57 KB | **8.3** | 6.5 | 2.44 | 0.35 | 10.48 | **30,720** | 0 | `long_sb` (74.2%) |
| `mhc_project_M48` (**80×**) | `(40,3)` | 27.8 | 43.0 | **246** | 57 KB | **8.3** | 38.6 | 5.46 | 3.50 | 14.71 | **92,160** | 0 | `long_sb` (53.3%) |
| `mhc_fin_norm_M1` (**80×**) | `(1,5)` | 9.4 | 6.3 | 30 | 1 KB | 8.3 | 35.3 | 0.03 | 0.03 | 13.30 | 0 | 0 | `long_sb` (40.9%) |
| `mhc_fin_norm_M6` (**80×**) | `(6,5)` | 9.5 | 6.3 | 30 | 1 KB | 8.2 | 38.0 | 0.08 | 0.11 | 15.80 | 0 | 0 | `long_sb` (121.0%) |
| `mhc_fin_norm_M48` (**80×**) | `(48,5)` | 9.3 | 10.9 | 30 | 1 KB | 36.5 | 31.9 | 0.52 | 0.78 | 16.80 | 0 | 0 | `long_sb` (75.8%) |
| `mhc_fin_sink_M6` (async) | `(6,1)` | 7.9 | 9.8 | 113 | 1 KB | 2.1 | 59.8 | 0.05 | 0.01 | 2.00 | 0 | 0 | `short_sb` (29.4%) |
| `glp_steer_M1` (on / **27×**) | `(1,1)` | 7.9 | 9.2 | 168 | 1 KB | 20.2 | 46.6 | 0.12 | 0.05 | **8.33** | 2 | 0 | `long_sb` (110.6%) |
| `glp_steer_M6` (on / **27×**) | `(6,1)` | 12.0 | 11.0 | 168 | 1 KB | 19.9 | 46.3 | 0.47 | 0.26 | **8.33** | 4 | 0 | `long_sb` (25.8%) |
| `glp_steer_M48` (on / **27×**) | `(48,1)` | 42.7 | 25.2 | 168 | 1 KB | 20.3 | 46.3 | **3.49** | **1.98** | **8.33** | 35 | 0 | `long_sb` (83.4%) |
| `glp_steer_off` (all `M`) | `(M,1)` | **3.8** | — | 168 | 1 KB | — | — | — | — | — | — | 0 | Early return (`103 µs/27L`) |
| `glp_steer_write_M48` | `(48,1)` | 24.3 | 15.4 | 64 | 1 KB | 20.3 | 62.1 | 1.50 | 1.49 | 17.70 | 0 | 0 | `long_sb` (75.8%) |
| `router_gate_M6` (**40×**) | `(6,8)` | 22.9 | 22.1 | 72 | 31 KB | 8.3 | 8.0 | 4.00 | 0.09 | 15.56 | 0 | 0 | `long_sb` (67.2%) |
| `router_gate_M48` (**40×**) | `(6,8)` | 37.0 | 27.0 | 91 | 43 KB | 8.3 | 37.1 | 4.43 | 0.60 | 16.00 | 0 | 0 | `long_sb` (58.4%) |

#### Key mHC, GLP & Router Findings
- **`mhc_project_streams` (80×/step = `1.41–2.22 ms/step`):**
  - `Grid = (40, 1)` (`5120 / 128 = 40` splits) leaves **8 of 48 SMs idle** at `M <= 16`.
  - **`ShBkSt = 30,720` (`M=1..16`) / `92,160` (`M=48`)** shared-memory store bank conflicts per call (**`2.46M–7.37M` conflicts/step**!) caused by `A_shared[row, c0 + v]` and `F_shared/F_mid/F_low` (`(32, 128)` FP32 = stride 128 banks) without swizzle padding!
  - `Regs = 246`, `SMEM = 57 KB`, `Occ = 8.3%`.
- **`mhc_finalize_norm` (80×/step = `752 µs/step`):**
  - Writes **both** `y` (`[M, 5120]` BF16) AND `yq`/`ysf` (`[M, 5120]` MXFP8) even though downstream block-32 projections (`fused_wqa_wkv`, `shared_up`, routed MoE) consume only `yq`/`ysf` (except router BF16 gate on the FFN entry). On the 40 attention entries, `y` BF16 is **completely unused dead write traffic** (`0.49 MB` at `M=48` × 40L = `19.6 MB/step`)!
- **`glp_steer` (27 layers `L11–37`):**
  - Good news: NVCC unrolls `chunks=2`, so **`LMEM = 0`** despite large local arrays (`Regs = 168`).
  - Wastage: runs at `LD_s/r = 8.33` (half-coalesced 16B loads due to `threads=320` striding across 3 ranks + 4 streams) and costs **`7.9–42.7 µs/L` (`213–1,153 µs/step`)** reading and writing `parts` + `residual` that the immediately following `mhc_project_streams` reads AGAIN! Even when unsteered (`rows=0`), it burns **`3.8 µs × 27 = 103 µs/step`** on launch overhead.
- **Router Gate (`TODO.md` #15 Sized!):**
  - `gemm_bf16_partials (384, 5120, shards=8)` is **replicated** across all TP ranks and takes **`22.8–24.5 µs/L` (`912–980 µs / 40L`)** at `M=1..16`, rising to **`37.0 µs/L` (`1.48 ms / 40L`)** at `M=48`.
  - Reads `3.95 MB` of BF16 weights (`172 GB/s` at `M=6`, dropping to `106 GB/s` at `M=48`), `Occ = 8.3%`, `L2 Hit = 2.5–8.0%`. Note: `FFN` L2 prefetch window targets router weights, so when `PERSIST_L2` / prefetch lands, router drops toward L2 speed (`~6–8 µs/L`).

---

### 3.5 Vocab / LM Head (`vocab.py`, TP3 Shard `N=43136, K=5120`)

Source receipts: [`vocab_l2pf_bench.json`](./receipts/vocab_l2pf_bench.json), [`vocab_l2pf_ncu.json`](./receipts/vocab_l2pf_ncu.json), [`deepdive_bench.json`](./receipts/deepdive_bench.json).

#### Hardware Counters (`ncu`, Cold-L2)

| Kernel & Shape | Grid | `ncu` (µs) | Regs | SMEM | Occ% | L2 Hit% | SysRd (MB) | L2Wr (MB) | Ev1st (MB) | **EvNrm (MB)** | LD s/r | **ShBkLd** | Top Stall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `vocab_x_norm_M6` | `(6,1)` | 9.3 | 18 | 1 KB | 16.3 | 17.0 | 0.07 | 0.01 | 0.01 | 0.08 | 4.00 | 0 | `long_sb` (52.8%) |
| `vocab_screen_M6` | `(1348,1)` | 987.6 | 72 | 81 KB | 8.3 | 27.6 | 221.72 | 2.93 | 0.12 | **307.00** | 15.22 | **1,725,440** | `long_sb` (39.5%) |
| `vocab_screen_M48` | `(1348,1)` | 1110.5 | 80 | 89 KB | 16.6 | 74.9 | 221.79 | **22.91** | 0.21 | **906.92** | 14.48 | **1,725,440** | `barrier` (30.0%) |
| `vocab_refine_gx40` (`act=640`) | `(40,1)` | 117.1 | **254** | 13 KB | **2.1** | 50.4 | 5.07 | 0.10 | 0.05 | 10.18 | 15.32 | 0 | `long_sb` (72.1%) |
| `vocab_refine_gx48` (`act=640`) | `(48,1)` | 121.3 | **254** | 13 KB | **2.1** | 50.4 | 5.07 | 0.10 | 0.05 | 10.19 | 15.32 | 0 | `long_sb` (73.1%) |
| `vocab_full_12bit_M6` | `(1,1348)` | 1470.3 | 78 | 97 KB | 8.2 | 21.3 | 331.73 | 1.16 | 0.10 | **421.89** | 14.98 | **1,725,440** | `long_sb` (54.9%) |

#### Confirmed Win — `refine_vocab_greedy_partials` `grid_x=40 -> 192` (Interleaved Cold-L2 A/B)

| Active Candidates (`M=6`) | Shipped `grid_x=40` (µs) | `grid_x=96` (µs) | `grid_x=144` (µs) | **`grid_x=192` (µs)** | Savings (`gx192` vs `gx40`) |
|---:|---:|---:|---:|---:|---:|
| `128` | 30.4 | 30.5 (-0.2) | 30.5 (+0.1) | **30.4** | `0.0 µs` (0% reg) |
| `320` | 42.7 | 42.7 (0.0) | 42.7 (0.0) | **42.7** | `0.0 µs` (0% reg) |
| `640` | 71.4 | 63.2 (-8.2) | 63.2 (-8.2) | **63.2** | **`-8.2 µs/call` (-11.5%)** |
| `1280` | 122.6 | 106.2 (-14.4) | 113.3 (-9.2) | **93.9** | **`-28.6 µs/call` (-23.3%)** |
| `2560` | 214.7 | 183.0 (-31.7) | 179.9 (-33.0) | **172.7** | **`-42.0 µs/call` (-19.6%)** |

- **Why `grid_x=40` was suboptimal on GB10:** `refine_vocab_greedy_partials` runs `threads=32` (1 warp/CTA) at `254` registers (`Occ = 2.1%`, `long_scoreboard = 72%`). `grid_x=40` leaves 8 SMs idle and allows only 1 warp/SM, starving LPDDR5X concurrency whenever `active_cnt > 320`. `grid_x=192` (4 warps/SM × 48 SMs, still $21\times$ fewer CTAs than unpersistent `5,392`!) matches `grid_x=40` at small `active_cnt` and saves **`-8` to `-42 µs/call`** (`-50` to `-250 µs/step` across Target + 5 DSpark Markov steps).
- **L2 Cache Evacuation & Bank Conflicts in `vocab_screen` / `vocab_packed_projection`:**
  - Both kernels incur **`1,725,440` SMEM load bank conflicts** per launch (`1,348 CTAs × 1,280 conflicts/CTA`).
  - Both stream `221.7–331.7 MB` with **`EvNrm` (0.1% `Ev1st`)**, flushing all 24 MiB of L2 cache! Tagging `W_q` / packed vocab loads `evict_first` (matching the archived B12X `0012` patch) prevents L2 thrashing between Target `lm_head` and DSpark!
  - At `M=48`, `vocab_screen_greedy_partials` writes **`22.91 MB`** to L2 (`2.77×` the `8.28 MB` `u_buf[48, 43136]` FP32 size) — worth inspecting `u_buf` / `partial_vals` store coalescing and whether `u_buf` can be BF16/FP16 when only used as upper bounds (`screen_head_base`).

---

### 3.6 L2 Prefetch & Eviction Audit (`l2_prefetch_kernel.py`, `l2_prefetch_base.py`, `model/l2_prefetch.py`)

Source receipts: [`vocab_l2pf_bench.json`](./receipts/vocab_l2pf_bench.json), [`vocab_l2pf_ncu.json`](./receipts/vocab_l2pf_ncu.json), [`deepdive_bench.json`](./receipts/deepdive_bench.json).

1. **`ncu` Proof of `l2_prefetch_kernel` Behavior (`15 MB` segment):**
   - `Grid = (1,1,1)`, `Regs = 16`, `SMEM = 1 KB`, `ncu` duration = `82.2 µs` (bench `65.5–74.5 µs`), `SysRd = 14.30 MB`, **`EvLst = 14.29 MB`** (`99.9%` tagged `evict_last`), `wait` stall = `66.6%` (`%globaltimer` spin loop).
   - When `wo_b` (`15.7 MB`) runs immediately after a completed `15 MB` prefetch, it accelerates from **`74.6 µs -> 16.2 µs` (`-58.4 µs`, 4.6× faster!)** — proving bulk TMA L2 prefetch works powerfully on GB10 **when the window is truly idle and undisturbed**.
2. **Dead Configuration Bug:** `config/cluster.json:117` sets `"VLLM_L2_PREFETCH_GRID": "2"`, **which is completely ignored**: `l2_prefetch_kernel.py:84` hardcodes `T.Kernel(1, threads=32)` and line 50 guards `if (blockIdx.x != 0 || threadIdx.x != 0) return;` (and `l2_prefetch_base.py:234` hardcodes `grid=[1, 1, 1]`).
3. **Critical `PERSIST_L2 = 0` Hardware Finding:**
   - `l2_prefetch_kernel` uses `createpolicy.fractional.L2::evict_last.b64 1.0`, **but `spark_ds41/model/l2_prefetch.py` never calls `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, ...)`** (leaving the driver set-aside at `0 MB`).
   - Direct test on `dgx2` (`deepdive_bench.json`): prefetch `15 MB` of `wo_b`, then stream a `20 MB` tensor (simulating intervening MoE/projection traffic), then run `wo_b`:
     - **`persist = 0 MB` (shipped):** `wo_b = 113.4 µs` (all `evict_last` lines were evicted!).
     - **`persist = 12 MB` (`cuCtxSetLimit` succeeded, `err = 0` on GB10!):** **`wo_b = 57.1 µs` (`-56.3 µs`, 2.0× faster!)**.
   - **Recommendation:** Test `PERSIST_L2 = 8..12 MB` specifically during decode (or process-wide if prefill regression is bounded on GB10 — note the `l2_prefetch_base.py` docstring only measured `84 MB` on RTX PRO 6000 SM120, never `8–12 MB` on GB10 SM121!).
4. **`200 ns` Pacing Contention Proof (`deepdive_bench.json`):**

| `delay_ns` | `15 MB` Prefetch Time (µs) | Achieved Fill BW (GB/s) | `wo_b` After Prefetch (µs) | `wo_b` Racing Prefetch (µs) | Contention Penalty vs Solo `58.1 µs` |
|---:|---:|---:|---:|---:|---:|
| `0 ns` | 68.7 | 218.2 | 24.4 *(FIFO drops!)* | 145.3 | `+87.2 µs` |
| **`200 ns` (shipped)** | **65.5** | **229.0** | **16.2** | **117.5** | **`+59.4 µs`** |
| **`400 ns`** | 109.3 | 137.3 | **16.3** | **99.1** | **`+41.0 µs` (`-18.4 µs`)** |
| **`600 ns`** | 151.6 | 98.9 | **16.2** | **96.5** | **`+38.4 µs` (`-21.0 µs`)** |
| `800 ns` | 206.5 | 72.6 | 16.2 | 137.7 | `+79.6 µs` |

- **Key Insight:** `64 KiB / 200 ns = 327 GB/s > 273 GB/s` GB10 peak! So `200 ns` does **not** throttle LPDDR5X bandwidth — it only prevents TMA FIFO overflow (making `200 ns` actually *faster* than `0 ns`: `65.5` vs `68.7 µs`!) while consuming **84% of LPDDR5X bandwidth (`229 GB/s`)**.
- Therefore:
  - During RoCE all-reduce windows (`FFN`, `NEXT`, ~35–50 µs idle DRAM), **`200 ns` is ideal** (fills `8–11.5 MB` during the RoCE wait; note `BUDGET_FFN = 12 MB` and `BUDGET_NEXT = 12 MB` take `~52 µs`, so any spillover beyond the RoCE window contends with `mhc_project` / `router` / `fused_wqa_wkv`!).
  - During `WO` / `COMP` windows (which overlap `sparse_mla` + `indexer`), **`200 ns` collides violently** — which is why `WO_BANDS` had to cut budget from `15 -> 10/12 MB`. Using **`400–600 ns` pacing specifically for `WO`/`COMP`** keeps 100% L2 hit (`16.2 µs`) while cutting concurrent memory contention by **`18–21 µs/layer`**!
- **`GPU_CACHEABLE_NO` Audit (`display_carveout.py`, `packed_bf16.py`):** `GPU_CACHEABLE_NO` bypasses L2 allocation at the page-table level for single-pass weights; note that any weight placed in a `GPU_CACHEABLE_NO` mapping **cannot** benefit from `l2_prefetch` (`cp.async.bulk.prefetch.L2`), so `GPU_CACHEABLE_NO` must remain restricted strictly to unprefetched streaming weights (routed MoE experts, packed vocab weights once compaction finishes — as `packed_bf16.py:75` correctly notes).

---

## 4. Summary of Hardcoded Tile / Stage / Constant Audit

| Module | Hardcoded Constant | Current Value | Audit Verdict on CUDA 13.5 + TileLang 0.1.16 |
|---|---|---|---|
| `moe.py:2187` | `fuse_swiglu` guard | `prefix == "prefill_"` only | **SUBOPTIMAL — Change:** Enable for `decode` (`block_M=16`) too (**`-0.90..-1.20 ms/40L`**, 100% bit-exact). |
| `moe.py:2042` | `down_num_stages` | `3` (TP3 `I=768`) | **KEEP:** Beats `s=2` across `M=1..24` (`-1.2..-13.8 µs/L`). |
| `wo.py:113` | `_wo_a_tile` `split=False` | Only `buckets 96, 128` (`groups>=3`) | **SUBOPTIMAL — Change:** Set `split=False, block_K=128` for **all** decode buckets (`16..128`) on `groups>=3` (**`-168..-364 µs/40L`**, 100% bit-exact). `block_K=64` (`TODO` #16) is slower on TP3. |
| `gemm.py:2785` | `shared_down` `(5120,768)` | `bN128 bK64 s2 t64` (`255` regs!) | **SUBOPTIMAL — Change:** Retune to `bN64 bK128 s3 t128` (or `bN32 bK128 s3 t128`) (**`-44..-112 µs/40L`**). |
| `gemm.py:2835` | `wo_b` `(5120,3072)` | `bN128 bK128 s3/s2` | **KEEP:** Verified `271.6 GB/s` (99.5% peak); beats `bN64`/`bN32` by `9–17 µs/L`. |
| `gemm.py:2753` | `fused_wqa_wkv` `(608,5120)` | `bN32 bK256 s4` (`19` CTAs) | **KEEP (or minor):** Split-K `shards=2/4` added `+0.6..+24 µs` partial-reduce overhead; `19` CTAs stays fastest despite 39.6% SM use. |
| `indexer.py:81-83` | `row_group=3`, `_BLOCKMAX_MIN_ROWS=97` | `R=3` decode, `R=4` prefill | **REGRESSION FOUND:** `R=3` still fastest vs `R=2/4`, **but spills `37.2 MB` to LMEM on CUDA 13.5** + `13M` SMEM bank conflicts in `contrib_bf16`. Fix swizzle + spill; screen lowering `_BLOCKMAX_MIN_ROWS` to `32–48` at `>=256K`. |
| `vocab.py:4333` | `refine_vocab` `r_grid_x` | `40` (1 warp/SM on 40/48 SMs) | **SUBOPTIMAL — Change:** Raise `r_grid_x` to **`192`** (4 warps/SM × 48 SMs; **`-8..-42 µs/call`**, `0 µs` regression at small `act`). |
| `mhc.py:79-80` | `BLOCK_H=128`, `BLOCK_M=16` | `40` CTAs, `246` regs, `30K–92K` `ShBkSt` | **SUBOPTIMAL SMEM LAYOUT:** Swizzle/pad `A_shared` & `F_shared/mid/low` to remove `2.5–7.4M` bank conflicts/step; skip dead BF16 `y` store in `finalize_norm` on attention entries. |
| `glp.py:49` | `threads=320`, `grid=(tokens,)` | `LD_s/r=8.33`, `3.8 µs` dead launch | **SUBOPTIMAL:** Gate launch when no rows are steered (`-103 µs/27L`), or fuse into `mhc_project_streams` (`-200..-800 µs/step`). |
| `l2_prefetch_kernel.py:22,84` | `_PACE_DELAY_NS=200`, `grid=1` | `PERSIST_L2=0`, dead `GRID=2` env | **SUBOPTIMAL:** Expose `PERSIST_L2=8..12 MB` for GB10; add `400–600 ns` pacing option for `WO`/`COMP` windows; clean up dead `VLLM_L2_PREFETCH_GRID=2`. |

---

## 5. Receipts & Cleanup Verification

All measurements were executed exclusively on `dgx2`; all temporary containers (`ncu-audit-dgx2`) and `/tmp/ncu-audit` files on `dgx2` were removed and verified clean. Saved JSON receipts in [`receipts/`](./receipts/):
- `moe_bench.json`, `moe_ncu.json`
- `dense_bench.json`, `dense_ncu.json`
- `attn_mhc_glp_bench.json`, `attn_mhc_glp_ncu.json`
- `vocab_l2pf_bench.json`, `vocab_l2pf_ncu.json`, `l2pf_chain_ncu.json`
- `confirm_bench.json`, `deepdive_bench.json`, `idx_rg_ncu.json`
