# Pure-TileLang Prefill Stack (`2026-12-18-tilelang-prefill`)

## Goal

Maximize cold prefill throughput, decode throughput (`C1..C64`), and determinism
on 4-node GB10 clusters (`tp4-ring` switchless and `tp4-switched`) using only:

1. Generic compiler support in TileLang (`0014-sm120-packed-fp4-smem-mxf8f6f4.patch`),
2. Pure-TileLang kernels in `packages/spark_ds41` (zero `.cu`/`.so` extensions),
3. Zero-SM `DirectMesh` collectives in `dgx-spark-networking v0.9.4` (zero PyNCCL),
4. Zero feature-toggle environment variables (only per-shape topology / concurrency
   tuning in cluster profiles).

All quality gates must hold without compromise: `KL = 0.00000 nats`, `0/0 --wide`
temperature-0 determinism across all 6 scenarios (`c8`, `staggered`, `mixed`,
`cached`, `again`, `mixed15`), `LRU 5/5`, `0` post-readiness TileLang JIT
compiles, `0` RDMA `packet_seq_err` delta, and zero decode regression.

## Causal Stack & Attribution

- **Base deployment commit:** `d389229a41c` (`exp/2026-12-17-prefill-wave2-3`,
  building on `dgx-spark-networking v0.9.4` Zero-SM `DirectMesh`, fail-closed
  RoCE-only zero-PyNCCL, complete-query SP prefill, `AB_FFN` Half-A/B overlap
  with 2-shard deferred `WO-B`, overlapped Engram prefetch, text-only
  `embed_tokens` reduce-scatter, and group-outer `WO-A`).
- **Final qualified commit:** `af965e04220` (`spark-ds41f:exp-tilelang-prefill-r4`).
- **Causal changes in this series:**
  1. `408fd309f5d` — Generic SM120 packed-FP4 SMEM TMA support in TileLang
     (`0014-sm120-packed-fp4-smem-mxf8f6f4.patch`), pure-TileLang packed-FP4
     `128x256` W2, native MXFP8 `WO-A` (decode & prefill), and direct MXFP8
     `SparseMLA` with fused Q-RoPE.
  2. `fbe12470a7c`, `0cd154eb535` — Pure-TileLang `128x384` packed-FP4
     `tall_gate_up` W1/W3 (`swizzle_panel=4`, `threads=256`, `90.37 KiB` SMEM,
     `0` register spills) and persistent 512-thread `moe_w2_l2_ticket_band`
     (`128x256` packed-FP4 W2 fused with L2-resident FP32 ticket-ordered
     combine, shared-expert add, and branchless DirectMesh band scatter;
     decode kept bit-exact to `r1`).
  3. `af965e04220` — Eliminated `w2_l2_ticket_band` local-memory register
     spills (`4,333,940` sectors/band -> `0`) via direct `tx < 256` SFB scale
     expansion overlapped before `barrier_wait` (dropping `SFC_shared`/`SFC8`
     `cp.async`), and aligned banded SP prefill to `default_moe_bands(5120) = 5`
     (`band_N = 1024`, power-of-2 `2048 B` row stride eliminating L2 set
     aliasing in `SendBuf`/`RecvSelf`, cutting exposed tail RDMA by 20%, and
     reducing DirectMesh exchange arena from `240 MiB` to `224 MiB`).
  4. `tp4-switched-c64.json` — Lossless `C64` (`max_num_seqs=64`, 384-row CUDA
     graph ladder, `4 MiB` RoCE all-reduce capacity, `16,896` batched token
     budget paired with `16,384` chunked prefill).
- **Attribution:** Commits adapting ideas from
  `drvincentvenus/spark-ds41f-prefill-15k` (`AB_FFN` overlap, Engram prefetch,
  text-only `embed_tokens` reduce-scatter, group-outer `WO-A`, descending tile
  schedule, CPU 16 proxy pinning, L2-resident ticket combine) carry
  `Co-authored-by: Vincenzo Venerito <60760800+drvincentvenus@users.noreply.github.com>`.
  TileLang `0014`, `DirectMesh`, zero-PyNCCL, `128x384` W1/W3, direct-SFB
  zero-spill W2, 5-band alignment, and `C64` are original work.

## Qualified Results (`r4`, Commit `af965e04220`, 2 Boots per Shape)

### 1. `tp4-ring` (`dgx1..dgx4`, `tp4.json`, `16,384` chunks, `C32`)

| Gate / Metric | Boot 1 (`20261218T051600Z`) | Boot 2 (`20261218T053405Z`) |
| --- | ---: | ---: |
| Boot to ready | `104.1 s` (5 new kernels) | `69.7 s` (warm cache) |
| Determinism `--wide` (6/6 scenarios) | `0/0` (`identical=true`) | `0/0` (`identical=true`) |
| `reference_sha256` / `long_sha256` | `c1c18ffb...` / `0c36b34c...` | `c1c18ffb...` / `0c36b34c...` |
| Quality gate (`LRU`) | `5/5` | `5/5` |
| Post-readiness JIT compiles | `0` | `0` |
| RDMA `packet_seq_err` delta (16 ports) | `0` | `0` |
| Min `MemAvailable` / swap growth | `12.06–14.25 GiB` / `0.0 GiB` | `12.16–14.33 GiB` / `0.0 GiB` |
| Max GPU temp / thermal slowdown | `59.0 C` / `0.0 ms` | `58.0 C` / `0.0 ms` |

**Cold Prefill (`sonar prefill`, 2 repeats/boot, tok/s):**

| Length | `r3` 16K (ref) | `r4` Boot 1 mean (rep1 / rep2) | `r4` Boot 2 mean (rep1 / rep2) | `r4` 2-boot mean |
| --- | ---: | ---: | ---: | ---: |
| `4,096` | `7,551` | `7,552` (`7,509` / `7,595`) | `7,558` (`7,540` / `7,576`) | **`7,555`** |
| `8,192` | `10,293` | `10,367` (`10,368` / `10,367`) | `10,373` (`10,351` / `10,394`) | **`10,370`** |
| `16,384` | `11,376` | `11,258` (`11,565` / `10,951`) | `11,290` (`11,596` / `10,984`) | **`11,274`** |
| `32,768` | `11,841` | `12,435` (`12,479` / `12,390`) | `12,410` (`12,441` / `12,379`) | **`12,422`** |
| `65,536` | `13,020` | `13,093` (`13,029` / `13,157`) | `13,066` (`12,950` / `13,181`) | **`13,079`** |
| `131,072` | `13,136` | `13,445` (`13,465` / `13,425`) | `13,441` (`13,363` / `13,519`) | **`13,443`** |
| `262,144` | `13,065` | `13,343` (`13,304` / `13,381`) | `13,448` (`13,459` / `13,436`) | **`13,395`** |
| `524,288` | `12,860` | `13,123` (`13,089` / `13,157`) | `13,156` (`13,134` / `13,179`) | **`13,140`** |

**Decode (`bin/spark bench`, aggregate / decode-window tok/s and step ms):**

| Case | Boot 1 agg / win (`step ms`) | Boot 2 agg / win (`step ms`) |
| --- | ---: | ---: |
| `prose-c1` | `95.3 / 101.4` (`25.80 ms`) | `95.5 / 101.7` (`25.93 ms`) |
| `prose-c2` | `169.7 / 180.7` (`25.26 ms`) | — |
| `prose-c4` | `314.4 / 336.5` (`26.24 ms`) | — |
| `prose-c8` | `536.5 / 579.0` (`30.30 ms`) | — |
| `prose-c16` | `838.6 / 909.2` (`37.83 ms`) | `836.4 / 903.9` (`37.93 ms`) |
| `prose-c32` | `1,110.3 / 1,220.3` (`54.47 ms`) | `1,110.6 / 1,223.2` (`54.30 ms`) |
| `code-c1` | `134.4 / 147.8` (`30.80 ms`) | `132.1 / 145.2` (`31.35 ms`) |
| `code-c16` | `1,061.6 / 1,182.3` (`54.57 ms`) | `1,053.5 / 1,172.9` (`55.22 ms`) |
| `code-c32` | `1,241.7 / 1,387.6` (`91.25 ms`) | `1,218.1 / 1,355.7` (`92.96 ms`) |

---

### 2. `tp4-switched` (`sp1..sp4`, `tp4-switched-c64.json`, `16,384` chunks, `C64`)

| Gate / Metric | Boot 1 (`20261218T051654Z`) | Boot 2 (`20261218T052947Z`) |
| --- | ---: | ---: |
| Boot to ready | `125.4 s` (5 new kernels) | `79.7 s` (warm cache) |
| Determinism `--wide` (6/6 scenarios) | `0/0` (`identical=true`) | `0/0` (`identical=true`) |
| `reference_sha256` / `long_sha256` | `c1c18ffb...` / `0c36b34c...` | `c1c18ffb...` / `0c36b34c...` |
| Quality gate (`LRU`) | `5/5` | `5/5` |
| Post-readiness JIT compiles | `0` | `0` |
| RDMA `packet_seq_err` delta (16 ports) | `0` | `0` |
| Min `MemAvailable` / swap growth | `9.83–11.93 GiB` / `0.0 GiB` | `9.85–12.01 GiB` / `0.0 GiB` |
| Max GPU temp / thermal slowdown | `59.0 C` / `0.0 ms` | `58.0 C` / `0.0 ms` |

**Cold Prefill (`sonar prefill`, 2 repeats/boot, tok/s):**

| Length | `r3` 12K (ref) | `r4` Boot 1 mean (rep1 / rep2) | `r4` Boot 2 mean (rep1 / rep2) | `r4` 2-boot mean |
| --- | ---: | ---: | ---: | ---: |
| `4,096` | `7,222` | `7,219` (`7,244` / `7,194`) | `7,259` (`7,221` / `7,298`) | **`7,239`** |
| `8,192` | `9,507` | `9,938` (`9,935` / `9,940`) | `9,724` (`9,539` / `9,908`) | **`9,831`** |
| `16,384` | `10,638` | `10,923` (`10,814` / `11,032`) | `10,969` (`11,031` / `10,908`) | **`10,946`** |
| `32,768` | `11,726` | `11,904` (`12,067` / `11,741`) | `11,871` (`11,856` / `11,886`) | **`11,888`** |
| `65,536` | `12,198` | `12,640` (`12,602` / `12,678`) | `12,657` (`12,599` / `12,716`) | **`12,649`** |
| `131,072` | `12,457` | `12,792` (`12,754` / `12,831`) | `12,832` (`12,849` / `12,814`) | **`12,812`** |
| `262,144` | `12,386` | `12,787` (`12,702` / `12,873`) | `12,795` (`12,694` / `12,896`) | **`12,791`** |
| `524,288` | `12,163` | `12,491` (`12,454` / `12,529`) | `12,487` (`12,435` / `12,539`) | **`12,489`** |

**Decode (`bin/spark bench --concurrency 1,16,32,64`, aggregate / decode-window tok/s and step ms):**

| Case | Boot 1 agg / win (`step ms`) | Boot 2 agg / win (`step ms`) |
| --- | ---: | ---: |
| `prose-c1` | `93.3 / 99.3` (`26.51 ms`) | `92.2 / 98.2` (`26.62 ms`) |
| `prose-c16` | `824.1 / 892.5` (`38.42 ms`) | `815.9 / 883.5` (`38.55 ms`) |
| `prose-c32` | `1,073.5 / 1,174.5` (`56.26 ms`) | `1,071.4 / 1,172.8` (`55.86 ms`) |
| `prose-c64` | `1,188.2 / 1,279.1` (`109.98 ms`) | `1,197.2 / 1,290.7` (`108.10 ms`) |
| `code-c1` | `128.5 / 140.9` (`32.14 ms`) | `129.1 / 142.0` (`31.89 ms`) |
| `code-c16` | `1,025.6 / 1,144.2` (`56.38 ms`) | `1,002.5 / 1,123.6` (`58.07 ms`) |
| `code-c32` | `1,225.9 / 1,368.0` (`91.52 ms`) | `1,253.8 / 1,405.0` (`88.66 ms`) |
| `code-c64` | `1,502.9 / 1,668.8` (`143.76 ms`) | `1,507.3 / 1,676.2` (`141.75 ms`) |

## Hardware Profiling (`ncu` on GB10 `sp5`) & Unfavorable / Rejected Runs

Every hypothesis was measured on GB10 (`sp5`) before promotion; unfavorable runs
are retained here rather than discarded:

1. **`w2_l2_ticket_band` `r3` vs `r4` (`ncu`, `M=16384`):**
   - `r3` (warp-0 `sfb_copies=8`, 4 bands): `4,333,940` local-memory spill
     sectors/band (`17.3M`/layer), `14.24 ms/layer`.
   - `r4` (`tx < 256` direct SFB, 5 bands, `band_N=1024`): **`0` load / `0`
     store spill sectors**, `126` regs/thread, `89.86 KiB` SMEM, `33.33%` active
     warps, `2.68 ms/band` (`13.40 ms/layer`, `-0.84 ms/layer` GPU across 40
     layers + 20% smaller exposed RDMA tail).
2. **`128x384` `tall_gate_up` (`ncu`, `M=16384`, skewed routing):**
   - `threads=256, swizzle_panel=4`: `11.19 ms/layer`, **`0` spill sectors**,
     `255` regs/thread, `90.37 KiB` SMEM, `59.97%` tensor-pipe active, `3.71%`
     barrier stall, `4.85%` long-scoreboard stall.
   - `threads=512, swizzle_panel=4` (rejected): `11.74 ms/layer` on skewed
     routing (`+22 ms/40L` slower).
   - `96x384` W1/W3 (rejected): `11.87 ms/layer` vs `11.75 ms/layer` at `16K`
     (25% more tiles under skewed routing).
   - Direct SFB in `tall_gate_up` (rejected): regressed `11.44 -> 16.50 ms/layer`
     (exposed global latency + spills at 255 regs).
3. **`16,384` vs `12,288` prefill chunks (live `r3` on `dgx1..dgx4`):**
   - `16,384` beat `12,288` at `16K` (`11,376` vs `11,229`), `65K` (`13,020` vs
     `12,827`), `131K` (`13,136` / `13,300` vs `13,043` / `13,152`), `262K`
     (`13,065` vs `12,991`), and `524K` (`12,860` vs `12,757`). Only `32K`
     favored `12K` (`12,259` vs `11,841`). Kept `16,384` chunks (`16,896`
     batched tokens for `C64`).
4. **Decode `16x128` MoE `W13` occupancy test (`sp5`, 4 cold weight sets + 64 MiB L2 flush):**
   - `ncu` showed decode `W13` uses `60.29 KiB` SMEM (1 CTA/SM, `8.33%` warps,
     `0` spills) vs `W2`'s `40.96 KiB` (2 CTAs/SM).
   - Cold-DRAM shootout proved `unp_s3` (baseline, 1 CTA/SM, 3-stage TMA) is
     **fastest across all realistic speculative decode batches (`B=3..48`)**:
     - `B=3`: `263.9 us` (base) vs `266.9` (`unp_s2`) vs `270.0` (`pk_s3`).
     - `B=4`: `328.4 us` (base) vs `335.6` (`unp_s2`) vs `339.7` (`pk_s3`).
     - `B=6`: `460.5 us` (base) vs `468.7` (`unp_s2`) vs `477.8` (`pk_s3`).
     - `B=16`: `1,154.8 us` (base) vs `1,169.1` (`unp_s2`) vs `1,180.4` (`pk_s3`).
   - Only `B=1` favored 2 CTAs/SM (`109.3` vs `119.5 us`). Because DSpark
     speculative decode runs `B_avg = 3.67`, 1 CTA/SM with 3-stage TMA saturates
     GB10's LPDDR5X (`~235 GB/s`) without cross-expert DRAM row thrashing;
     kept `unp_s3` unchanged.
   - Earlier `r2` packed-FP4 4-stage decode `W2` (`042cdf4b343`, reverted in
     `0cd154eb535`) regressed decode on live cluster and was discarded.
5. **Decode dense `gemm_mxfp8` audit (`sp5`, `ncu`, `B=4`):**
   - `wq_b (8192x1280)`: `55.68 us`, `0` spill sectors, `63` regs, `59.14 KiB` SMEM.
   - `shared_gate_up (2304x5120)`: `61.82 us`, `0` spill sectors, `63` regs, `59.14 KiB` SMEM.
6. **`SparseMLA` 64H/32I variants (`sp5`):**
   - `64H/32I Full-KV` (`104.6 KiB`) exceeds SM120's `101.376 KiB` hard SMEM cap.
   - `64H/32I KV_half` (`95.5 KiB`, `254` regs, `0` spills) was `8.66` vs `9.15 ms`
     at `L=4096`, limited by 6 barriers/chunk (`21.4%` barrier + `22.4%`
     long-scoreboard stall); deferred pending in-register KV dequantization.
   - `64-row C_chunk` aliased into `B_shared` (rejected): slower (`14.14` vs
     `13.28 ms`) and broke `0-ULP` due to TMA swizzle aliasing.

## Per-Shape Tuning Matrix

No feature toggles are carried in runtime code; only cluster-shape parameters
vary in `config/cluster.json` and fabric topology dispatch:

| Parameter | `tp4-ring` (switchless) | `tp4-switched` | `tp3-triangle` | `tp2-*` | `tp5..tp8` |
| --- | --- | --- | --- | --- | --- |
| Fabric / relay | DirectMesh 50/50 dual-rail CW/CCW ring | DirectMesh direct all-to-all (1-hop) | DirectMesh 1-hop triangle | DirectMesh 1-hop point-to-point | DirectMesh multi-hop / switched |
| `default_moe_bands(5120)` | `5` (`band_N=1024`) | `5` (`band_N=1024`) | `5` (`band_N=1024`) | `5` (`band_N=1024`) | `5` (`band_N=1024`) |
| Prefill chunk / batched tokens | `16,384` (`16,896` at `C64`) | `16,384` (`16,896` at `C64`) | `12,288` or `16,384` (memory-bound; `tp3-triangle-4k` uses `4,096`) | `8,192` / `12,288` (fit KV/RAM) | `16,384` (scale SP local rows `M/TP`) |
| `max_num_seqs` / CUDA graph max | `32` (`192`) or `64` (`384`) | `32` (`192`) or `64` (`384`) | `32` (`192`); verify `MemAvailable >= 8 GiB` before `C64` | `16`–`32` (KV budget limited) | `64` (`384`+) |
| RoCE AR capacity / dispatch max | `2 MiB` (`C32`) / `4 MiB` (`C64`) | `2 MiB` (`C32`) / `4 MiB` (`C64`) | `2 MiB` (`C32`) / `4 MiB` (`C64`) | `2 MiB` (`C32`) | `4 MiB` (`C64`) |
| RoCE AG / max collective bytes | `16 MiB` (`C32`) / `24 MiB` (`C64`) | `16 MiB` (`C32`) / `24 MiB` (`C64`) | `16 MiB` (`C32`) / `24 MiB` (`C64`) | `16 MiB` | `24 MiB` |
| Dedicated CPU core pinning | Proxy 19, TP 18, Core 17, Mesh 16, Relay 15 | Proxy 19, TP 18, Core 17, Mesh 16 | Proxy 19, TP 18, Core 17, Mesh 16 | Proxy 19, TP 18, Core 17, Mesh 16 | Same big-core layout |

---

## Multi-Shape Release Polish (`r13z9`–`r13z12`, Commit `77d93f51827`)

- **Candidate image:** `spark-ds41f:exp-tilelang-prefill-r13z12` (`sha256:14dee1a10d90919aa2122eb40a3e0071f9f5f25a4a13031f9ea5b11fdf43ee67`), `vllm` tree `93a72cf82b90f0e4df0abf4dd8ec16af661f3008` (`44` seam patches on `f07ca06331e1`), `spark_ds41` tree `52cdb5433360d3c73891611b2534dd114f3f1d000a28fce19bd2c3022c2d656f`, `tilelang` tree `8a2a6bc6baa90703ce70297d3ee3de577a9cb37e`, `sparknet` tree `252987a9963576dc3f83dd6deb49fadb2b75361b`, `nccl` tree `bae6b6ad4d6c885814fc36115821dbd5232c4217`.
- **Additions integrated on top of `r4` across all 16 shapes (`tp1`, `tp2-direct`, `tp2-switched`, `tp3-triangle`, `tp3-switched`, `tp3-triangle-4k`, `tp4-ring`, `tp4-switched`, `tp5..tp8-switched`, `pp2-tp2-ring`, `pp2-tp2..tp4-switched`, plus `tp4-switched-c64`):**
  1. **Unpacked-FP4 SMEM restoration for `M = 2..15` decode (`moe.py`):** Restored `T.float4_e2m1_unpacked` (`packed_b=False`) across `w13_fused_swiglu_1bit`, `_w2_fused_combine_1bit_impl`, and `_mega_decode_moe_1bit_impl`, eliminating per-layer packed-FP4 unpack overhead during cold-DRAM speculative decode while retaining packed-FP4 TMA for `128x384` / `128x256` prefill tiles.
  2. **Lossless Coupled Gumbel-Max (`KL = 0.00000`) for `T > 0` stock sampling & `speculative.draft_quantization`:** Enabled coupled uniform Gumbel-Max verification (`scale=1.0, relax=False`, Cauchy-Schwarz `W_q` `CERT=2` screening) on `deepseek-v4.1-flash` (`T > 0, top_p = 1.0`), preserving exact target distributions while lifting sampled draft acceptance; exposed `"speculative": {"draft_quantization": true}` in cluster profiles.
  3. **Four co-served endpoints on one engine (`0.0` ULP cross-request isolation):**
     - `deepseek-v4.1-flash` (stock `DeepSeek-V4.1-Flash-1214`),
     - `deepseek-v4.1-flash-weightless` (`msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40`, `glp.dsv41-flash-1214-GLP-40-L1-39.gguf`, `rev 551591433fca`, `alpha=0.75`, `T=0.3, top_p=0.95`),
     - `deepseek-v4.1-flash-lite` (built-in low-latency selector with boolean technique switches `moe`, `relax_acceptance`, `dead_rows_tau`, `gcouple_scale`, `reasoning_effort="low"`, `thinking_token_budget=512`),
     - `deepseek-v4.1-flash-ultra` (`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2`, rank-16 LoRA adapter, `rev a239f1e9c284`, guarded for non-CED SP prefill and `>=16K` `prompt_logprobs=1`).
  4. **Segmented SP prefill interleaving & `PP=2` communicator policy:** 8-segment prefill layer slicing (`[2,5,8,11,14,17,20]`, `max_interleave_steps=1`) cuts concurrent decode p90 stall under `131K` prefill by `76–80%` on `TP1..TP8`; `pp2-*` overlays keep `VLLM_DISABLE_PYNCCL="0"` for inter-stage `PyNcclCommunicator` / `PPTransport` and disable `prefill_layer_segments` (with `NCCL_MIN_NCHANNELS` omitted on `oneshot-switched`).
  5. **`1,048,576`-token (`1M`) context on `tp1` and `tp2-*`:** Leaf-first `128 GiB`/rank `SparkNVMeKVConnector` offload + parallel multi-stream `io_uring` Disk-Engram reader (`PLE_PAR_MIN_JOBS=64`), with `5,480` slots on `tp1` (`1.5 GiB` GPU KV) and `10,240` slots/rank on `tp2-*` (`8` sequences, `3.0 GiB` GPU KV).
  6. **Runtime hardening & prior candidate parity (`candidate-84..86`):** 3-part `#1419` multimodal Disk-Engram timeout suspension (`_reader.c` atomic `timeout_pause_depth` + `model_state.py` admission drain), `#1417` ZMTP heartbeats (`HEARTBEAT_IVL=5000`, `HEARTBEAT_TIMEOUT=30000`, `HEARTBEAT_TTL=30000`), `#1420` two-tier BOS-cosine sink (`70000 / 40000`, `bos_cos=0.7`), `#1425` incremental DSML JSON streaming, `#1436` greedy loop termination, `#1457` `thinking_mode`, and host `doctor` / `cluster` UX polish.

### Correctness, Determinism & Unit-Test Gates (`r13z12`)

- **Host unit tests:** `1,130/1,130` passed (`python3 -m unittest discover -s tests -p "test_*.py"`), `0` `qualified_recipe_problems` warnings across all 16 shapes.
- **`spark_ds41` GPU container tests (`dgx1`):** `211/211` passed; full `230`-file `scripts/release_tests.py` container bundle (`sp8`, `check` = `0` classification problems): `14,223` passed, `658` skipped, `0` batch-variant / bit-unequal findings (`1` `DeepseekV41ModelState.__new__` stub test in `test_engram_vision_timeout.py` lacked `state.ced_state = None`; both real GPU reader tests in that file passed).
- **`sonar_determinism.py --wide` (`tp4-ring`):** `6/6` scenarios (`c8`, `staggered`, `mixed`, `cached`, `again`, `mixed15`) passed with `0` token diffs and `0` logprob diffs.
- **`tool_gate.py` (`tp4-ring`):** `60/60` (`100%`) strict passes on `deepseek-v4.1-flash` across `T = 0.0 / 0.3 / 1.0` (`0` derailments, `0` DSML leaks); `0` derailments and `0` DSML leaks on `deepseek-v4.1-flash-weightless` (`T = 0.3 / 1.0`).
- **4-endpoint isolation & issue regressions (`tp4-ring`):** `0.0` logprob ULP drift when `stock`, `weightless`, `lite`, and `ultra` execute in the same concurrent decode batch; `ultra` `18,410`-token `prompt_logprobs=1` HTTP 200; `#1436` greedy FLSA prompt terminated cleanly (`Final answer: 684`); `#1420` short non-thinking prompts `0` sink collapses / `0` `<ds_safety>` leaks; `#1425` streamed nested-JSON tool call valid; `#1457` `thinking_mode="chat"` clean; cross-topology `release` `model` step `rank1_fraction = 1.0`, `perplexity = 1.2805`, byte-identical `outputs_sha256` (`edcd1f66a2b7...`) across `tp4-ring` and `tp4-switched`.

### Measured Suite & Sizing Runs (`r13z9`–`r13z12`, All Runs Retained)

- **`tp4-ring` (`dgx1..dgx4`, 64 KiB pages):**
  - `r13z9` Boot 1: `single-stream` `90.54 tok/s`; `release` `c16 = 242.32`, `c8 = 199.38`, `prefill` `32K = 13,981`, `131K = 15,264`, `262K = 15,362`, `524K = 15,079`, `1M = 14,340 tok/s` (`69.68 s` TTFT on `994,697` tokens, `+48.3%` vs `1209`), `stall` p90 `-79.5%`.
  - `r13z12` Boot 1: `single-stream` `90.05` mean / `91.33` per-user p50 (`TPOT p50 = 10.92 ms`); `sampled` `c16 = 235.90`, `c8 = 194.47`, `c1 = 85.89` (`86.94` p50); `c32` `c32 = 288.60`, `c24 = 265.52`, `c32-sampled = 283.77`, `poisson-c32 = 255.19` (`> 1209`'s `254.13`), `stall-31` worst wait `-55.7%` (`1.888 -> 0.837 s`) / p90 `-76.3%` (`1.692 -> 0.401 s`); first `release` attempt interrupted mid-`c16` when controller sleep allowed the 15-minute lab heartbeat watchdog to restore `1214` (retained in `results/private/r13z12/suites/tp4-ring-b1-release`); resumed full `release` (`tp4-ring-b1-release-full`): `grid` `1x2 @4K = 13.20 ms` (`forward_ms = 10.73 ms`), `1x3 @1016K = 13.52 ms`, `c16 = 242.66`, `c8 = 198.58`, `poisson = 179.93`, `stall-3` probe TTFT p50 `0.58 s` (`-63%` vs `1209`), `stall-11` `0.69 s`, `stall-15` `0.81 s`, `prefill` `r1` `32K = 14,284`, `131K = 15,025`, `262K = 15,098`, `524K = 14,856`, `1M = 14,184 tok/s`.
- **`tp4-switched` (`sp1..sp4`, 4 KiB pages):**
  - `r13z9` Boot 1: `single-stream` `86.46 tok/s`, `sampled`, `c32`, `release` (`0` failures).
  - `r13z12` Boot 1: `single-stream` `86.39 tok/s`, `sampled` (`0` failures), `c32` (`c32 = 280.83`, `c24 = 259.35`, `c32-sampled = 278.89`, `stall-23 = 0.862 s`), `release` (`c16 = 232.65`, `prefill` `32K = 12,982`, `131K = 14,405`, `262K = 14,375`, `524K = 14,246`, `1M = 13,632 tok/s`, `ci95 = 0.55%`, `0` failures).
  - `r13z12` Boot 2: `single-stream` + `sampled` (`c16 = 228.17`, `c8 = 187.30`, `0` failures).
- **`tp3-switched` (`sp5..sp7`, 4 KiB pages):**
  - `r13z9` Boot 1 (`4.25 GiB` KV): `single-stream` `66.99 tok/s`, `sampled`, `release-tp3` `1M` prefill `r1 = 9,295 tok/s`; trimmed `kv_cache_memory_bytes` to `3.75 GiB` (`4026531840` + `64 GiB` NVMe KV offload) in `0cd23f24266` to maintain `>4.4 GiB` `MemAvailable` on 4 KiB-page hosts.
- **`tp2-switched` (`sp5..sp6`, 4 KiB pages without `memory-saver`) — 4 KiB-page sizing progression (all 3 sizing runs retained):**
  - `10,720` slots: cold JIT compiled all 747 kernels cleanly (`10.0 GiB` free), then dipped `117 MiB` below the `3.00 GiB` startup memguard (`2.886 GiB`) during CUDA graph capture.
  - `10,560` slots (`0cd23f24266`): booted cleanly (`4.28 / 5.66 GiB` free post-boot, `4.21 / 5.66 GiB` post-`C=8`), passed `quality 5/5`, `decode` (`112.0 tok/s` @ `C=4`), and `sampled` (`83.7%` acceptance) at `4.11 GiB`, then lazy allocation of `16,448`-row segmented SP mHC carry + `expandable_segments` on the first `16K` prefill chunk consumed `2.23 GiB` (`1.88 GiB < 2.00 GiB` steady memguard).
  - `10,240` slots (`66fa9727113`, `256` experts/layer × `40` layers, `+640` slots above `1209`): booted cleanly, passed `quality 5/5`, `decode` (10 rounds converged), `sampled` (`prose-c1 = 0.8458`, `prose-c4 = 0.8968`, `code-c1 = 2.5594`, `code-c4 = 2.2829` acc/draft), and `16K..131K` segmented SP prefill (`131K = 4,459 / 4,549 tok/s`, `0` memguard trips). Applied identical `10,240` slots to `tp2-direct.json`.
- **`tp1` (`sp7` & `sp8`, `5,480` slots, `1M` context, 4 KiB pages without `memory-saver`):**
  - `r13z9` Boot 1 (`sp8`): `MemAvailable = 3.79 GiB` warm, `quality 5/5`, `decode`, `sampled` (`0.9555` prose / `3.0156` code acc/draft), `131K` prefill `2,971 tok/s`.
  - `r13z12` Boot 1 (`sp7`): cold JIT + CUDA graphs completed at `MemAvailable = 4.86 GiB` (`+1.86 GiB` above `3.0 GiB` startup guard), 4-endpoint probe passed, `quality 5/5`, `decode` (10 rounds converged), `sampled` (`prose-c1 = 0.9760`, `code-c1 = 3.0609` acc/draft), `prefill` running.
